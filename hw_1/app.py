import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import r2_score

from charts import show_market, show_market_patterns, show_test_errors, show_weights


HERE = Path(__file__).resolve().parent
FUEL = {"Diesel": "Дизель", "Petrol": "Бензин", "LPG": "Газ (LPG)", "CNG": "Метан (CNG)"}
GEARBOX = {"Manual": "Механика", "Automatic": "Автомат"}
SELLER = {"Individual": "Частное лицо", "Dealer": "Дилер", "Trustmark Dealer": "Сертифицированный дилер"}
OWNER = {
    "First Owner": "Первый", "Second Owner": "Второй", "Third Owner": "Третий",
    "Fourth & Above Owner": "Четвёртый и далее", "Test Drive Car": "Тест-драйв",
}
FEATURES = {
    "year": "Год выпуска", "km_driven": "Пробег", "engine": "Объём двигателя",
    "max_power": "Мощность", "mileage": "Экономичность", "fuel": "Топливо",
    "transmission": "Коробка передач", "seller_type": "Продавец", "owner": "Владелец", "seats": "Число мест",
}
DEFAULTS = {
    "year": 2014, "km_driven": 70000, "fuel": "Diesel", "seller_type": "Individual",
    "transmission": "Manual", "owner": "First Owner", "mileage": 19.37, "engine": 1248,
    "max_power": 81.86, "seats": 5,
}
ALTO = {
    **DEFAULTS, "year": 2011, "km_driven": 72000, "fuel": "Petrol", "owner": "Second Owner",
    "mileage": 19.7, "engine": 796, "max_power": 46.3,
}
MIN_GROUP = 10


@st.cache_resource
def load_model():
    with (HERE / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_datasets():
    train = pd.read_csv(HERE / "train_prices.csv")
    test = pd.read_csv(HERE / "test_cars.csv")
    return train, test


def number(value):
    return f"{value:,.0f}".replace(",", " ")


def money(value):
    return f"{number(value)} ₹"


def coefficient_labels(model):
    labels = FEATURES.copy()
    for prefix, options in [("fuel", FUEL), ("seller_type", SELLER), ("transmission", GEARBOX), ("owner", OWNER)]:
        for value, label in options.items():
            labels[f"{prefix}_{value}"] = f"{FEATURES[prefix]} · {label.lower()}"
    encoder = model.named_steps["preprocessor"].named_transformers_["onehot"]
    for seats in encoder.categories_[-1]:
        labels[f"seats_{seats}"] = f"Число мест · {seats}"
    return labels


def select_example(values):
    st.session_state.update(values)
    st.session_state.est_car = pd.DataFrame([values], columns=DEFAULTS)


def car_form(model):
    with st.form("car_form"):
        st.subheader("Параметры автомобиля")
        left, right = st.columns(2)
        with left:
            year = st.number_input("Год выпуска", 1983, 2020, value=None, key="year")
            engine = st.number_input("Объём двигателя, см³", 624, 3604, value=None, key="engine")
            fuel = st.selectbox("Топливо", list(FUEL), format_func=FUEL.get, key="fuel")
            mileage = st.number_input("Экономичность", 0.0, 42.0, value=None, step=0.1, key="mileage",
                                      help="Сколько км машина проезжает на литре бензина или дизеля, либо на килограмме газа.")
            seller = st.selectbox("Продавец", list(SELLER), format_func=SELLER.get, key="seller_type")
        with right:
            km = st.number_input("Пробег, км", 0, 2360457, value=None, step=1000, key="km_driven")
            power = st.number_input("Мощность, bhp", 0.0, 400.0, value=None, step=1.0, key="max_power",
                                    help="Мощность двигателя в тормозных лошадиных силах (bhp).")
            gearbox = st.selectbox("Коробка передач", list(GEARBOX), format_func=GEARBOX.get, key="transmission")
            seats = st.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], key="seats")
            owner = st.selectbox("Владелец по счёту", list(OWNER), format_func=OWNER.get, key="owner")
        submitted = st.form_submit_button("Рассчитать цену", type="primary", width="stretch")

    with st.expander("Проверить на примере из теста"):
        st.write("Maruti Alto LX 2011 года, 72 000 км. Цена в данных — 140 000 ₹.")
        st.button("Рассчитать для Maruti Alto", on_click=select_example, args=(ALTO,))
        st.button("Вернуть исходные параметры", on_click=select_example, args=(DEFAULTS,), type="tertiary")

    if submitted:
        values = dict(year=year, km_driven=km, fuel=fuel, seller_type=seller, transmission=gearbox,
                      owner=owner, mileage=mileage, engine=engine, max_power=power, seats=seats)
        if any(value is None for value in values.values()):
            st.error("Заполни все поля, чтобы рассчитать новую цену.")
            return None
        st.session_state.est_car = pd.DataFrame([values], columns=model.feature_names_in_)
    return st.session_state.est_car


def show_breakdown(model, car):
    scaled = model[:-1].transform(car)[0]
    names = model.named_steps["preprocessor"].get_feature_names_out()
    ridge = model.named_steps["ridge"]
    # Центрирование даёт вклад даже у One-Hot столбцов, в которых до скейлинга стоял ноль.
    terms = pd.Series(scaled * ridge.coef_, index=names)
    grouped = {}
    for feature, label in FEATURES.items():
        columns = [name for name in names if name == feature or name.startswith(feature + "_")]
        grouped[label] = terms[columns].sum()
    amounts = pd.Series(grouped).sort_values(key=abs, ascending=False)
    with st.expander("Как сложилась эта оценка"):
        st.write(f"Расчёт начинается с **{money(ridge.intercept_)}** — базового уровня Ridge. "
                 "Дальше модель прибавляет вклады характеристик этой машины.")
        data = amounts.rename_axis("Характеристика").rename("Вклад").reset_index()
        data["Вклад"] = data["Вклад"].map(lambda v: f"{v:+,.0f} ₹".replace(",", " "))
        st.table(data.set_index("Характеристика"))
        st.caption("Вклад равен весу признака, умноженному на его значение после стандартизации. "
                   "Для категорий вклады столбцов One-Hot сложены. Значения в таблице округлены.")


def show_estimate(model, car, train, accuracy_note):
    row = car.iloc[0]
    price = model.predict(car)[0]
    with st.container(key="price_panel", border=True):
        st.caption(f"{FUEL[row.fuel]}  ·  {GEARBOX[row.transmission]}".upper())
        if price > 0:
            st.metric("Оценка модели", money(price))
        else:
            st.subheader("Достоверной оценки нет")
            st.write(f"Ridge выдала {money(price)}. Линейная формула допускает нулевой и отрицательный результат.")
        st.write(f"{row.year} г.  ·  {number(row.km_driven)} км  ·  {row.max_power:g} bhp")

    with st.container(border=True):
        st.markdown("#### Цены похожих машин")
        start, end = row.year - 2, row.year + 2
        prices = train.loc[train.year.between(start, end) & train.fuel.eq(row.fuel)
                           & train.transmission.eq(row.transmission), "selling_price"]
        st.caption(f"{start}–{end} г. выпуска · {FUEL[row.fuel]} · {GEARBOX[row.transmission]} · "
                   f"машин в выборке: {number(len(prices))}")
        if prices.empty:
            st.info("В обучающей выборке нет машин с таким сочетанием года, топлива и коробки.")
        elif len(prices) < MIN_GROUP:
            st.info(f"Для сравнения нужно хотя бы {MIN_GROUP} машин. В этой группе слишком мало примеров.")
        else:
            q1, median, q3 = prices.quantile([0.25, 0.5, 0.75])
            st.metric("Медианная цена группы", money(median))
            st.write(f"Половина машин в группе стоила от **{money(q1)}** до **{money(q3)}**.")
        st.caption("При подборе учитываются год, топливо и коробка. Пробег, марка и комплектация могут отличаться.")
    st.caption(accuracy_note)
    show_breakdown(model, car)


st.set_page_config(page_title="Оценка автомобиля", layout="wide")
st.html("""
<style>
.st-key-price_panel {
    background: linear-gradient(115deg, #10394a, #125457);
    border-color: #235c64;
    color: #f2fbf8;
    padding: 1.4rem 1.6rem;
}
.st-key-price_panel [data-testid="stCaptionContainer"] p {
    color: #b0ded7; font-size: .73rem; font-weight: 650; letter-spacing: .10em;
}
.st-key-price_panel [data-testid="stMarkdownContainer"] p,
.st-key-price_panel [data-testid="stMetricLabel"],
.st-key-price_panel [data-testid="stMetricValue"],
.st-key-price_panel h3 { color: #f2fbf8; }
.st-key-price_panel [data-testid="stMetricValue"] {
    font-size: clamp(2rem, 4vw, 3.5rem); font-weight: 650; letter-spacing: -.045em;
}
</style>
""")
st.title("Оценка стоимости автомобиля")
st.caption("Индия · подержанные автомобили 1983–2020 годов выпуска · цены в индийских рупиях")
estimate_tab, market_tab, model_tab = st.tabs(["Оценить машину", "Цены в выборке", "Модель и точность"])
model = load_model()
train, test = load_datasets()
test["prediction"] = model.predict(test[model.feature_names_in_])
test["within_ten"] = ((test["prediction"] - test["selling_price"]).abs() / test["selling_price"]) <= 0.1
hits = test["within_ten"].sum()
accuracy_note = f"На тесте прогноз уложился в ±10% от цены у {number(hits)} из {number(len(test))} машин."
if "est_car" not in st.session_state:
    select_example(DEFAULTS)

with estimate_tab:
    inputs, result = st.columns([1.1, 1], gap="large")
    with inputs:
        car = car_form(model)
    with result:
        if car is not None:
            show_estimate(model, car, train, accuracy_note)

with market_tab:
    st.subheader("За сколько продавали машины")
    st.caption(f"В обучающей выборке {number(len(train))} машин после удаления повторов по признакам.")
    show_market(train)
    show_market_patterns(train)

with model_tab:
    st.subheader("Как Ridge справилась на тесте")
    metrics = st.columns(3)
    hit_rate = f"{hits / len(test):.1%}".replace(".", ",")
    r2 = r2_score(test["selling_price"], test["prediction"])
    negatives = test["prediction"].lt(0).sum()
    metrics[0].metric("В пределах ±10% от цены", hit_rate, border=True)
    metrics[1].metric("R² на тесте", f"{r2:.3f}".replace(".", ","), border=True,
                      help="Доля разброса фактических цен, которую объяснила модель.")
    metrics[2].metric("Отрицательных прогнозов", f"{number(negatives)} из {number(len(test))}", border=True)
    show_test_errors(test)
    show_weights(model, coefficient_labels(model))
