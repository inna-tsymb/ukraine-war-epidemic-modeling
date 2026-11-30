"""
Аналіз електронних пошт спільноти Офісу ветеранів KSE.
Запуск: python vo_emails_analysis.py

Перед запуском:
1. Встанови шлях до файлу (змінна FILE_PATH)
2. Встав перелік пошт для видалення (список EMAILS_TO_REMOVE)
3. pip install pandas openpyxl xlsxwriter
"""

import pandas as pd
import sys
from collections import Counter
from datetime import datetime

# ============================================================
# НАЛАШТУВАННЯ — заповни перед запуском
# ============================================================

FILE_PATH = "/home/dark/projects/projects/ukraine-war-epidemic-modeling/base_vo.xlsx"  

# Пошти, які треба видалити з усіх списків (lowercase)
EMAILS_TO_REMOVE = [
    "vbaikovets@kse.org.ua",
    "tizmaylova@kse.org.ua",
    "dbaikovets@kse.org.ua",
    "kadamenko@kse.org.ua",
    "dhorban@kse.org.ua",
    "rpylypovych@kse.org.ua",
    "veterans@kse.org.ua",
    "veteran.ai.project@gmail.com",
    "adamenkokatev@gmail.com",
    "dhumanitskyi@kse.org.ua",
    "skostenko@kse.org.ua"
]

# ============================================================

def clean_email(val):
    """Нормалізація email: lowercase, strip."""
    if pd.isna(val):
        return None
    return str(val).strip().lower()

def parse_date(val):
    """Спроба розпарсити дату з різних форматів."""
    if pd.isna(val):
        return None
    # pandas Timestamp / python datetime
    if isinstance(val, (datetime, pd.Timestamp)):
        return val.to_pydatetime() if hasattr(val, 'to_pydatetime') else val
    # числовий Excel serial date (напр. 45678)
    if isinstance(val, (int, float)):
        try:
            return pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(val))
        except Exception:
            pass
    val = str(val).strip()
    if not val:
        return None
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y",
                "%d.%m.%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%d.%m.%Y %H:%M", "%Y-%m-%dT%H:%M:%S",
                "%m/%d/%Y %H:%M:%S", "%d-%m-%Y", "%d-%m-%Y %H:%M:%S"):
        try:
            return datetime.strptime(val, fmt)
        except ValueError:
            continue
    # останній fallback — pandas
    try:
        return pd.to_datetime(val, dayfirst=True).to_pydatetime()
    except Exception:
        return None

def read_sheet(xls, sheet_name):
    """Читає лист без заголовків."""
    return pd.read_excel(xls, sheet_name=sheet_name, header=None)

def process_all(file_path):
    xls = pd.ExcelFile(file_path)
    print(f"Знайдені вкладки: {xls.sheet_names}\n")

    all_records = []

    # --- Навчальні програми: col0=програма, col1=email ---
    df = read_sheet(xls, "Навчальні програми")
    for _, row in df.iterrows():
        email = clean_email(row.get(1))
        if email:
            all_records.append({
                "email": email,
                "дата": None,
                "активність": str(row.get(0, "")).strip() if pd.notna(row.get(0)) else "Навчальна програма",
                "напрямок": "Освітній",
                "категорія": "Навчальні програми",
            })

    # --- Гранти консультації: col0=email, col1=дата ---
    df = read_sheet(xls, "Гранти консультації")
    for _, row in df.iterrows():
        email = clean_email(row.get(0))
        if email:
            all_records.append({
                "email": email,
                "дата": parse_date(row.get(1)),
                "активність": "Гранти консультації",
                "напрямок": "Освітній",
                "категорія": "Гранти консультації",
            })

    # --- Гранти лекції: col0=email, col1=дата ---
    df = read_sheet(xls, "Гранти лекції")
    for _, row in df.iterrows():
        email = clean_email(row.get(0))
        if email:
            all_records.append({
                "email": email,
                "дата": parse_date(row.get(1)),
                "активність": "Гранти лекції",
                "напрямок": "Освітній",
                "категорія": "Гранти лекції",
            })

    # --- Кар'єрне консультації: col0=дата, col1=email, з рядка 3 (index 2) ---
    df = read_sheet(xls, "Карєрне консультації")
    for idx, row in df.iterrows():
        if idx < 2:  # пропускаємо перші 2 рядки
            continue
        email = clean_email(row.get(1))
        if email:
            all_records.append({
                "email": email,
                "дата": parse_date(row.get(0)),
                "активність": "Кар'єрні консультації",
                "напрямок": "Освітній",
                "категорія": "Кар'єрні консультації",
            })

    # --- Кар'єрні лекції: col0=email, col1=дата ---
    df = read_sheet(xls, "Карєрне ленкції")
    for _, row in df.iterrows():
        email = clean_email(row.get(0))
        if email:
            all_records.append({
                "email": email,
                "дата": parse_date(row.get(1)),
                "активність": "Кар'єрні лекції",
                "напрямок": "Освітній",
                "категорія": "Кар'єрні лекції",
            })

    # --- Спорт активності: col0=email, col1=дата, col2=активність ---
    df = read_sheet(xls, "Спорт активності")
    for _, row in df.iterrows():
        email = clean_email(row.get(0))
        if email:
            activity = str(row.get(2, "")).strip() if pd.notna(row.get(2)) else "Спорт"
            all_records.append({
                "email": email,
                "дата": parse_date(row.get(1)),
                "активність": activity,
                "напрямок": "Спортивний",
                "категорія": "Спорт тренування",
            })

    # --- Зовн спільнота (Whats App): col0=email, col1=дата ---
    df = read_sheet(xls, "Зовн спільнота (Whats App)")
    for _, row in df.iterrows():
        email = clean_email(row.get(0))
        if email:
            all_records.append({
                "email": email,
                "дата": parse_date(row.get(1)),
                "активність": "WhatsApp спільнота",
                "напрямок": "Спільнота",
                "категорія": "WhatsApp",
            })

    # --- Події: col0=email, col1=дата, col2=подія ---
    df = read_sheet(xls, "події")
    for _, row in df.iterrows():
        email = clean_email(row.get(0))
        if email:
            event = str(row.get(2, "")).strip() if pd.notna(row.get(2)) else "Подія"
            # Спортивні події визначаємо за ключовими словами
            sport_keywords = ["гольф", "джиу", "тенніс", "теніс", "тенііс",
                              "спорт", "біг", "футбол", "волейбол", "баскетбол",
                              "pitch", "putt", "p&p", "pitch&putt"]
            is_sport = any(kw in event.lower() for kw in sport_keywords)
            all_records.append({
                "email": email,
                "дата": parse_date(row.get(1)),
                "активність": event,
                "напрямок": "Спортивний" if is_sport else "Спільнота",
                "категорія": "Спортивні події" if is_sport else "Події (неспортивні)",
            })

    return pd.DataFrame(all_records)


def main():
    if FILE_PATH.startswith("шлях"):
        print("❌ Встанови FILE_PATH — шлях до xlsx файлу!")
        sys.exit(1)

    print("=" * 60)
    print("Аналіз електронних пошт спільноти ОВ")
    print("=" * 60)

    # --- Зчитування ---
    df = process_all(FILE_PATH)
    print(f"\nВсього записів зчитано: {len(df)}")
    print(f"Унікальних email: {df['email'].nunique()}")

    # --- Видалення заданих пошт ---
    remove_set = {e.strip().lower() for e in EMAILS_TO_REMOVE if e.strip()}
    if remove_set:
        before = len(df)
        df = df[~df["email"].isin(remove_set)].reset_index(drop=True)
        print(f"\nВидалено записів зі списку виключень: {before - len(df)}")
        print(f"Залишилось записів: {len(df)}")

    # --- Валідація email ---
    invalid = df[~df["email"].str.contains(r"@.*\.", na=False)]
    if len(invalid) > 0:
        print(f"\n⚠️  Знайдено {len(invalid)} записів з невалідними email:")
        print(invalid[["email", "категорія"]].to_string(index=False))
        df = df[df["email"].str.contains(r"@.*\.", na=False)].reset_index(drop=True)

    # --- Діагностика дат ---
    no_date = df[df["дата"].isna()]
    has_date = df[df["дата"].notna()]
    print(f"\n--- Діагностика дат ---")
    print(f"Записів з датою: {len(has_date)}")
    print(f"Записів без дати: {len(no_date)}")
    if len(no_date) > 0:
        print("Без дат по категоріях:")
        for cat, cnt in no_date["категорія"].value_counts().items():
            print(f"  {cat}: {cnt}")
        # Показати зразки сирих значень для дебагу
        print("\nЗразки незпарсених дат (перші 10 по категоріях):")
        xls = pd.ExcelFile(FILE_PATH)
        for sheet in xls.sheet_names:
            raw = pd.read_excel(xls, sheet_name=sheet, header=None)
            # знайти стовпець, де мала б бути дата
            print(f"\n  [{sheet}] dtypes: {dict(raw.dtypes)}")
            if len(raw) > 0:
                print(f"  Перший рядок: {raw.iloc[0].tolist()}")
                if len(raw) > 1:
                    print(f"  Другий рядок: {raw.iloc[1].tolist()}")

    # --- Перевірка записів з 2024 роком ---
    df_2024 = df[df["дата"].apply(lambda d: d.year == 2024 if pd.notna(d) and hasattr(d, 'year') else False)]
    if len(df_2024) > 0:
        print(f"\n⚠️  Знайдено {len(df_2024)} записів з 2024 роком:")
        for _, row in df_2024.iterrows():
            print(f"  email: {row['email']}, дата: {row['дата']}, категорія: {row['категорія']}, активність: {row['активність']}")
        # Показати сирі значення з оригіналу для цих email
        print("\n  Сирі рядки з оригінального файлу для цих email:")
        emails_2024 = set(df_2024["email"])
        xls2 = pd.ExcelFile(FILE_PATH)
        for sheet in xls2.sheet_names:
            raw = pd.read_excel(xls2, sheet_name=sheet, header=None)
            for idx, row in raw.iterrows():
                row_emails = [str(v).strip().lower() for v in row if pd.notna(v) and "@" in str(v)]
                if any(e in emails_2024 for e in row_emails):
                    print(f"    [{sheet}] рядок {idx}: {row.tolist()}")
    else:
        print("\nЗаписів з 2024 роком не знайдено.")

    # ============================================================
    # 1. ДУБЛІ В МЕЖАХ ОДНІЄЇ АКТИВНОСТІ
    # ============================================================
    print("\n" + "=" * 60)
    print("1. ДУБЛІ В МЕЖАХ ОДНІЄЇ АКТИВНОСТІ")
    print("=" * 60)

    dupes_within = df.groupby(["email", "активність"]).size().reset_index(name="count")
    dupes_within = dupes_within[dupes_within["count"] > 1]

    if len(dupes_within) > 0:
        print(f"\nЗнайдено {len(dupes_within)} пар email+активність з дублями:")
        for _, row in dupes_within.iterrows():
            print(f"  {row['email']} — {row['активність']} ({row['count']} разів)")
        total_dupes = dupes_within["count"].sum() - len(dupes_within)
        print(f"\nЗагалом зайвих записів (дублів): {total_dupes}")

        # Видаляємо дублі, залишаємо перший
        df = df.drop_duplicates(subset=["email", "активність"], keep="first").reset_index(drop=True)
        print(f"Після дедуплікації: {len(df)} записів")
    else:
        print("\nДублів у межах однієї активності не знайдено.")

    # ============================================================
    # 2. ДУБЛІ МІЖ РІЗНИМИ АКТИВНОСТЯМИ (учасники кількох)
    # ============================================================
    print("\n" + "=" * 60)
    print("2. УЧАСНИКИ КІЛЬКОХ АКТИВНОСТЕЙ")
    print("=" * 60)

    multi = df.groupby("email")["активність"].apply(list).reset_index()
    multi["кількість"] = multi["активність"].apply(len)
    multi = multi[multi["кількість"] > 1].sort_values("кількість", ascending=False)

    if len(multi) > 0:
        print(f"\n{len(multi)} учасників зареєстровані на кілька активностей:\n")
        for _, row in multi.iterrows():
            acts = ", ".join(row["активність"])
            print(f"  {row['email']} ({row['кількість']} акт.): {acts}")
    else:
        print("Немає учасників з кількома активностями.")

    # ============================================================
    # 3. СТАТИСТИКА
    # ============================================================
    print("\n" + "=" * 60)
    print("3. ЗАГАЛЬНА СТАТИСТИКА")
    print("=" * 60)

    print(f"\nВсього унікальних учасників: {df['email'].nunique()}")
    print(f"Всього записів (email × активність): {len(df)}")

    # За напрямками
    print("\n--- За напрямками ---")
    by_dir = df.groupby("напрямок")["email"].nunique().sort_values(ascending=False)
    for d, c in by_dir.items():
        print(f"  {d}: {c} унік. учасників")

    # За категоріями
    print("\n--- За категоріями ---")
    by_cat = df.groupby("категорія")["email"].nunique().sort_values(ascending=False)
    for cat, c in by_cat.items():
        print(f"  {cat}: {c} унік. учасників")

    # За конкретними активностями
    print("\n--- За активностями (топ-20) ---")
    by_act = df.groupby("активність")["email"].nunique().sort_values(ascending=False).head(20)
    for act, c in by_act.items():
        print(f"  {act}: {c}")

    # За роками (якщо є дати)
    df_dated = df[df["дата"].notna()].copy()
    if len(df_dated) > 0:
        df_dated["рік"] = df_dated["дата"].apply(lambda d: d.year if d else None)
        print("\n--- За роками реєстрації ---")
        by_year = df_dated.groupby("рік")["email"].nunique().sort_index()
        for y, c in by_year.items():
            print(f"  {int(y)}: {c} унік. учасників")

        # Роки × напрямки
        print("\n--- Роки × Напрямки ---")
        pivot = df_dated.pivot_table(
            index="рік", columns="напрямок",
            values="email", aggfunc="nunique", fill_value=0
        )
        print(pivot.to_string())

        # За місяцями поточного/останнього року
        latest_year = int(df_dated["рік"].max())
        df_latest = df_dated[df_dated["рік"] == latest_year].copy()
        if len(df_latest) > 0:
            df_latest["місяць"] = df_latest["дата"].apply(lambda d: d.month)
            print(f"\n--- Помісячно за {latest_year} рік ---")
            by_month = df_latest.groupby("місяць")["email"].nunique().sort_index()
            month_names = {1:"Січ",2:"Лют",3:"Бер",4:"Кві",5:"Тра",6:"Чер",
                           7:"Лип",8:"Сер",9:"Вер",10:"Жов",11:"Лис",12:"Гру"}
            for m, c in by_month.items():
                print(f"  {month_names.get(int(m), m)}: {c}")

    # Перетин напрямків
    print("\n--- Перетин напрямків ---")
    email_dirs = df.groupby("email")["напрямок"].apply(set).reset_index()
    email_dirs["напрямки"] = email_dirs["напрямок"].apply(lambda s: " + ".join(sorted(s)))
    combo_counts = email_dirs["напрямки"].value_counts()
    for combo, c in combo_counts.items():
        print(f"  {combo}: {c} учасників")

    # ============================================================
    # 4. ЗБЕРЕЖЕННЯ РЕЗУЛЬТАТІВ
    # ============================================================
    out_path = FILE_PATH.replace(".xlsx", "_аналіз.xlsx")
    with pd.ExcelWriter(out_path, engine="xlsxwriter") as writer:
        # Зведена таблиця
        df.to_excel(writer, sheet_name="Зведена", index=False)

        # Дублі між активностями
        if len(multi) > 0:
            multi_out = multi.copy()
            multi_out["активності"] = multi_out["активність"].apply(lambda x: "; ".join(x))
            multi_out[["email", "кількість", "активності"]].to_excel(
                writer, sheet_name="Кілька активностей", index=False)

        # Статистика за напрямками
        by_dir.reset_index().rename(
            columns={"email": "унік_учасників"}
        ).to_excel(writer, sheet_name="Стат напрямки", index=False)

        # Статистика за активностями
        df.groupby("активність")["email"].nunique().reset_index().rename(
            columns={"email": "унік_учасників"}
        ).sort_values("унік_учасників", ascending=False).to_excel(
            writer, sheet_name="Стат активності", index=False)

        # Перетин напрямків
        combo_counts.reset_index().rename(
            columns={"index": "напрямки", "напрямки": "count"} if pd.__version__ < "2"
            else {"напрямки": "комбінація", "count": "учасників"}
        ).to_excel(writer, sheet_name="Перетин напрямків", index=False)

    print(f"\n✅ Результати збережено: {out_path}")
    print("   Вкладки: Зведена | Кілька активностей | Стат напрямки | Стат активності | Перетин напрямків")


if __name__ == "__main__":
    main()